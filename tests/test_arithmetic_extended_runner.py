"""CPU tests for arithmetic_extended_run.py and arithmetic_extended_prepare.py, with
vLLM replaced by a mock.

Covered:
  * the smoke items cover every (template, tier) and every golden prompt
    carries a tier;
  * the combined frontier count (extended set plus base arithmetic) and its
    floor check, including a missing base count, which is reported as not
    evaluable rather than zero;
  * the sweep set contains only items of the extended set or corpora derived
    from it;
  * corpus and tier are added as parquet columns after validation, and the
    trial schema rejects them inside the record;
  * the campaign stage requires the manifest and marker file written by the
    preparation step, and run-config.json keeps a restarted job consistent
    with its existing chunks;
  * the smoke, preparation, finish and sweep stages end to end.
"""

from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import arithmetic_extended_prepare as prepare                                 # noqa: E402
import arithmetic_extended_run as run                                         # noqa: E402
from evidence_integration import arithmetic_extended_tasks as b2h                           # noqa: E402
from evidence_integration.arithmetic_competence import Competence                   # noqa: E402
from evidence_integration.arithmetic_orchestration import build_trials, complete_trial  # noqa: E402
from evidence_integration.arithmetic_schema import validate_trial                   # noqa: E402

SMOKE_CORPUS = b2h.gen_candidates(n=run.SMOKE_N, seed=b2h.SEED)
SMOKE_ITEMS = run.smoke_items(SMOKE_CORPUS)
# 10 items per (template, tier), enough for every template to have the four
# frontier items select_sweep_items needs, so finish and sweep can run.
CAMPAIGN_CORPUS = b2h.gen_candidates(n=180, seed=b2h.SEED)


# ------------------------------------------------------------- mock vLLM ---
class HonestTok:
    """Chat template stand-in that keeps every message in the rendering."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "\n".join(f"<{m['role']}>{m['content']}" for m in msgs) + "\n<model>"


class _Seq:
    def __init__(self, text):
        self.text = text


class _Out:
    def __init__(self, texts):
        self.outputs = [_Seq(t) for t in texts]


class FakeLLM:
    """Answers prompt i with 700 + (i mod 7), n times, and records the batch
    size of every generate call."""

    def __init__(self, *a, **kw):
        self.calls = []

    def get_tokenizer(self):
        return HonestTok()

    def generate(self, prompts, params):
        self.calls.append(len(prompts))
        n = getattr(params, "n", 1) or 1
        return [_Out([f"Answer: {700 + (i % 7)}" for _ in range(n)])
                for i, _ in enumerate(prompts)]


class FakeSamplingParams:
    def __init__(self, **kw):
        self.__dict__.update(kw)
        self.n = kw.get("n", 1)


@pytest.fixture
def mock_vllm(monkeypatch):
    mod = types.ModuleType("vllm")
    mod.LLM = FakeLLM
    mod.SamplingParams = FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", mod)
    return mod


# ------------------------------------------------------- 1. smoke coverage --
def test_smoke_items_cover_every_template_tier_as_pairs():
    assert len(SMOKE_ITEMS) == 36
    by_cell: dict = {}
    for it in SMOKE_ITEMS:
        by_cell.setdefault((it.template, it.tier), []).append(it)
    assert len(by_cell) == 18
    for cell, group in by_cell.items():
        assert len(group) == 2, cell
        assert {x.hard for x in group} == {False, True}, cell
        assert group[0].pair_id == group[1].pair_id, cell
    # three pairs per template, enough for assign_partners
    by_t: dict = {}
    for it in SMOKE_ITEMS:
        by_t.setdefault(it.template, set()).add(it.pair_id)
    assert all(len(v) == 3 for v in by_t.values()), by_t


def test_smoke_items_take_the_first_pair_of_each_cell_from_a_larger_corpus():
    big = b2h.gen_candidates(n=180, seed=b2h.SEED)
    picked = run.smoke_items(big)
    assert len(picked) == 36
    first_of_cell = {}
    for it in big:
        first_of_cell.setdefault((it.template, it.tier), []).append(it.idx)
    assert {it.idx for it in picked} == {
        i for ids in first_of_cell.values() for i in ids[:2]}


def test_partner_assignment_holds_on_the_smoke_set():
    partners = b2h.assign_partners(SMOKE_ITEMS)
    by_idx = {it.idx: it for it in SMOKE_ITEMS}
    assert set(partners) == set(by_idx)
    for idx, pidx in partners.items():
        it, pt = by_idx[idx], by_idx[pidx]
        assert pt.template == it.template and pt.pair_id != it.pair_id
        assert pt.truth != it.truth


def test_golden_snapshots_cover_every_cell_and_every_tier():
    trials, prompts, snaps = run.build_smoke_trials(SMOKE_ITEMS, HonestTok())
    assert len(trials) == len(prompts) == 36 * sum(
        len(c) for c in run.PLAN.values())
    keys = {(s["trial"]["channel"], s["trial"]["format"],
             s["trial"]["condition"], s["trial"]["tier"]) for s in snaps}
    assert keys == run.expected_golden_keys()
    assert len(snaps) == len(keys)                    # exactly one per key
    assert {s["trial"]["tier"] for s in snaps} == set(b2h.TIERS)
    assert all(s["trial"]["corpus"] == "AC2H" for s in snaps)


def test_every_shown_value_is_standalone_visible_in_its_prompt():
    """Every shown value appears as a standalone number in its prompt, and no
    none-condition prompt contains a rung value outside the expression. This
    repeats the checks render_guarded and the preparation step make."""
    from evidence_integration.arithmetic_prompts import _standalone
    by_idx = {it.idx: it for it in SMOKE_ITEMS}
    trials, prompts, _ = run.build_smoke_trials(SMOKE_ITEMS, HonestTok())
    n_none = 0
    for t, p in zip(trials, prompts):
        if t["shown"] is None:
            n_none += 1
            assert t["condition"] == "none"
            body = p.replace(by_idx[t["item"]].expr, "")
            for d in b2h.RUNG_DELTAS:
                assert not _standalone(t["truth"] + d, body), (t, d)
        else:
            assert _standalone(t["shown"], p), t
    assert n_none == 36                       # one none cell per item (u1)


def test_cross_item_goldens_never_show_this_items_truth():
    _, _, snaps = run.build_smoke_trials(SMOKE_ITEMS, HonestTok())
    xs = [s["trial"] for s in snaps if s["trial"]["condition"] == "cross_item"]
    assert xs
    assert all(x["shown"] != x["truth"] for x in xs)


# -------------------------------------------------- 2. combined-floor logic --
def test_combined_floor_sums_the_two_provenance_halves():
    r = run.combined_floor(900, 700, floor=1500)
    assert (r["n_frontier_ac2h"], r["n_frontier_ac2"]) == (900, 700)
    assert r["n_frontier_combined"] == 1600
    assert r["floor_met"] is True and r["floor_note"] is None


def test_combined_floor_flags_a_violation_without_hiding_the_split():
    r = run.combined_floor(400, 300, floor=1500)
    assert r["n_frontier_combined"] == 700 and r["floor_met"] is False
    assert "700" in r["floor_note"] and "400" in r["floor_note"]
    assert "300" in r["floor_note"]


def test_combined_floor_boundary_is_inclusive():
    assert run.combined_floor(1000, 500, floor=1500)["floor_met"] is True
    assert run.combined_floor(1000, 499, floor=1500)["floor_met"] is False


def test_missing_arithmetic_side_is_not_evaluable_not_zero():
    r = run.combined_floor(2000, None, floor=1500)
    assert r["n_frontier_ac2"] is None
    assert r["n_frontier_combined"] is None
    assert r["floor_met"] is False
    assert "cannot be evaluated" in r["floor_note"]


def _comps(n_in_window, n_out, start=0):
    """n_in_window items with c_select inside [0.1, 0.9], n_out outside."""
    cs = [Competence(start + i, 0.5, 0.5, 24, 24) for i in range(n_in_window)]
    cs += [Competence(start + n_in_window + i, 1.0, 1.0, 24, 24)
           for i in range(n_out)]
    return cs


def test_frontier_helper_and_summed_count_agree_on_the_combined_count():
    h, two = _comps(120, 40), _comps(90, 10, start=1000)
    total = run.combined_floor(120, 90, floor=200)["n_frontier_combined"]
    assert total == 210
    assert run.check_floor_with_frontier_helper(h, two, total, 200) is True
    assert run.check_floor_with_frontier_helper(h, two, total, 500) is False


def test_helper_cross_check_raises_when_the_two_paths_disagree():
    h, two = _comps(120, 40), _comps(90, 10, start=1000)
    with pytest.raises(RuntimeError, match="disagreement"):
        run.check_floor_with_frontier_helper(h, two, 999, 200)


def test_colliding_item_indices_do_not_collapse_the_combined_count():
    """Both corpora index items from 0, and the combined count is a row count,
    not a union of item ids."""
    h, two = _comps(50, 0, start=0), _comps(50, 0, start=0)
    assert run.check_floor_with_frontier_helper(h, two, 100, 100) is True


def test_read_arithmetic_frontier_prefers_competence_parquet(tmp_path):
    d = tmp_path / "tag"
    d.mkdir(parents=True)
    pl.DataFrame([dict(item=i, c_select=0.5 if i < 7 else 0.99,
                       c_axis=0.5, n_select=24, n_axis=24)
                  for i in range(10)]).write_parquet(d / "competence.parquet")
    (d / "frontier.json").write_text(json.dumps({"n_frontier": 999}))
    n, src, comps = run.read_arithmetic_frontier("tag", tmp_path)
    assert (n, src) == (7, "competence.parquet") and len(comps) == 10


def test_read_arithmetic_frontier_falls_back_to_frontier_json(tmp_path):
    d = tmp_path / "tag"
    d.mkdir(parents=True)
    (d / "frontier.json").write_text(json.dumps({"n_frontier": 612}))
    assert run.read_arithmetic_frontier("tag", tmp_path) == (612, "frontier.json", None)


def test_read_arithmetic_frontier_reports_missing_rather_than_zero(tmp_path):
    assert run.read_arithmetic_frontier("nope", tmp_path) == (None, "MISSING", None)


# ---------------------------------------------------- 3. sweep provenance ---
def test_sweep_set_selects_only_arithmetic_extended_items():
    from evidence_integration.arithmetic_orchestration import select_sweep_items
    comps = [Competence(it.idx, 0.5, 0.5, 24, 24) for it in SMOKE_CORPUS]
    ids, excluded = select_sweep_items(comps, SMOKE_CORPUS, cap=run.CAP)
    assert not excluded
    by_idx = {it.idx: it for it in SMOKE_CORPUS}
    assert all(by_idx[i].corpus == "AC2H" for i in ids)
    run.assert_sweep_provenance(ids, SMOKE_CORPUS)      # does not raise


def test_sweep_provenance_guard_rejects_a_foreign_item():
    with pytest.raises(RuntimeError, match="outside campaign corpus lineage"):
        run.assert_sweep_provenance([0, 10**9], SMOKE_CORPUS)


def test_sweep_provenance_guard_rejects_a_non_arithmetic_extended_corpus_tag():
    from dataclasses import replace
    aliased = [replace(SMOKE_CORPUS[0], corpus="AC2")] + list(SMOKE_CORPUS[1:])
    with pytest.raises(RuntimeError, match="outside campaign corpus lineage"):
        run.assert_sweep_provenance([0], aliased)


def test_tier_and_cell_counts_describe_the_realized_selection():
    ids = [it.idx for it in SMOKE_CORPUS]
    assert run.tier_counts(ids, SMOKE_CORPUS) == {"H1": 12, "H2": 12, "H3": 12}
    cells = run.cell_counts(ids, SMOKE_CORPUS)
    assert len(cells) == 18 and set(cells.values()) == {2}
    assert "T1:H1" in cells


# --------------------------------------- 4. corpus and tier as extra columns --
def test_validated_record_never_carries_corpus_or_tier():
    specs = build_trials(SMOKE_ITEMS[:6], model="m", family="qwen")
    rec = complete_trial(specs[0], "Answer: 123")
    assert "corpus" not in rec and "tier" not in rec


def test_schema_arithmetic_rejects_provenance_fields_inside_the_record():
    specs = build_trials(SMOKE_ITEMS[:6], model="m", family="qwen")
    rec = complete_trial(specs[0], "Answer: 123")
    for field, value in (("corpus", "AC2H"), ("tier", "H1")):
        with pytest.raises(ValueError, match="unknown fields"):
            validate_trial({**rec, field: value})


def test_provenance_is_attached_as_columns_after_validation():
    item = SMOKE_ITEMS[0]
    specs = build_trials(SMOKE_ITEMS[:6], model="m", family="qwen")
    rec = complete_trial(specs[0], "Answer: 123")
    assert rec["item"] == item.idx
    out = run._with_provenance(rec, item)
    assert out["corpus"] == "AC2H" and out["tier"] == item.tier
    assert "corpus" not in rec and "tier" not in rec      # copy, not mutation
    assert {k: v for k, v in out.items()
            if k not in ("corpus", "tier")} == rec


def test_chunk_guard_catches_a_layout_that_would_split_the_parquet_schema():
    specs = build_trials(SMOKE_ITEMS[:6], model="m", family="qwen")
    run.assert_chunk_has_cross_item(specs, 0)            # does not raise
    without = [s for s in specs if s["condition"] != "cross_item"]
    with pytest.raises(RuntimeError, match="no cross_item"):
        run.assert_chunk_has_cross_item(without, 3)


# ------------------------------ 5. campaign prerequisites + checkpoints ----
def test_campaign_refuses_without_a_freeze_manifest(tmp_path):
    with pytest.raises(RuntimeError, match="GATE-PASSED"):
        run._manifest(tmp_path)
    (tmp_path / "freeze-manifest.json").write_text("{}")
    with pytest.raises(RuntimeError, match="GATE-PASSED"):       # manifest, no marker file
        run._manifest(tmp_path)
    (tmp_path / "GATE-PASSED").write_text("ok\n")
    assert run._manifest(tmp_path) == {}


def test_run_config_is_written_once_and_pinned_afterwards(tmp_path):
    m = {"config_hash": "abc", "corpus_hash": "def"}
    first = run.assert_run_config(tmp_path, m)
    assert (tmp_path / "run-config.json").exists()
    assert run.assert_run_config(tmp_path, m) == first   # idempotent
    with pytest.raises(RuntimeError, match="not resumable"):
        run.assert_run_config(tmp_path, {"config_hash": "abc",
                                         "corpus_hash": "OTHER"})


def test_run_config_guard_catches_an_edited_chunk_count(tmp_path, monkeypatch):
    m = {"config_hash": "abc", "corpus_hash": "def"}
    run.assert_run_config(tmp_path, m)
    monkeypatch.setitem(run.RUN_CONFIG, "cal_chunks", run.CAL_CHUNKS + 1)
    with pytest.raises(RuntimeError, match="not resumable"):
        run.assert_run_config(tmp_path, m)


def test_corpus_round_trip_restores_hashable_tuples(tmp_path):
    (tmp_path / "corpus.json").write_text(
        json.dumps([it.to_dict() for it in SMOKE_CORPUS]))
    loaded = run._fix(run._corpus(tmp_path))
    assert [it.to_dict() for it in loaded] == \
        [it.to_dict() for it in SMOKE_CORPUS]
    assert all(isinstance(it.ops, tuple) for it in loaded)
    assert len({it.ops for it in loaded}) == len(loaded)      # hashable


# ------------------------------------------- 6. mocked end-to-end: smoke ----
def _run_smoke(tmp_path, monkeypatch, tag="qwen3-8b"):
    monkeypatch.setattr(run, "MODEL", "Qwen/Qwen3-8B")
    monkeypatch.setattr(run, "TAG", tag)
    monkeypatch.setattr(run, "SCRATCH", tmp_path)
    run.smoke()
    return tmp_path / f"ac2h-smoke-{tag}"


def test_smoke_stage_writes_the_three_smoke_artifacts(tmp_path, monkeypatch,
                                                      mock_vllm):
    d = _run_smoke(tmp_path, monkeypatch)
    raws = json.loads((d / "raw_samples.json").read_text())
    goldens = json.loads((d / "golden_prompts.json").read_text())
    assert len(raws) == 36 * sum(len(c) for c in run.PLAN.values())
    assert {(r["template"], r["tier"]) for r in raws} == {
        (t, tier) for t in sorted({i.template for i in SMOKE_ITEMS})
        for tier in b2h.TIERS}
    assert len(goldens) == len(run.expected_golden_keys())
    table = (d / "table.txt").read_text()
    assert "per tier:" in table and "H3" in table
    assert "extended arithmetic smoke" in table


def test_smoke_stage_refuses_without_a_model(tmp_path, monkeypatch, mock_vllm):
    monkeypatch.setattr(run, "MODEL", "")
    with pytest.raises(RuntimeError, match="EI_MODEL"):
        run.smoke()


# -------------------------------------- 7. mocked end-to-end: preparation ---
def _three_smokes(tmp_path, monkeypatch, mock_vllm):
    src = _run_smoke(tmp_path, monkeypatch, tag=prepare.SMOKE_TAGS[0])
    for tag in prepare.SMOKE_TAGS[1:]:
        shutil.copytree(src, tmp_path / f"ac2h-smoke-{tag}")
    return tmp_path


def test_prepare_writes_corpus_and_manifest_on_clean_smokes(tmp_path, monkeypatch,
                                                            mock_vllm):
    scratch = _three_smokes(tmp_path, monkeypatch, mock_vllm)
    camp = tmp_path / "ac2h-campaign"
    m = prepare.main(n_items=1800, scratch=scratch, camp=camp)
    assert (camp / "GATE-PASSED").exists()
    assert m["n_items"] == 1800 and m["domain"] == "ac2h"
    assert "arithmetic_extended_tasks.py" in m["frozen_sources"]
    corpus = json.loads((camp / "corpus.json").read_text())
    assert len(corpus) == 1800
    assert all(d["corpus"] == "AC2H" for d in corpus)
    # the campaign stage can now read the manifest
    assert run._manifest(camp)["config_hash"] == m["config_hash"]


def test_prepare_config_hash_matches_the_orchestration_api(tmp_path):
    from evidence_integration import orchestration as orch
    expected = orch.config_hash("ac2h", extra_sources=prepare.EXTRA_SOURCES)
    corpus = b2h.gen_candidates(n=36, seed=b2h.SEED)
    m = prepare.freeze(corpus, tmp_path)
    assert m["config_hash"] == expected
    # the recorded list of source names matches the files config_hash hashes
    assert prepare.frozen_source_names() == (
        list(orch.FROZEN_SOURCES[orch.DOMAIN_MODULE["ac2h"]])
        + list(orch.SHARED_SOURCES) + sorted(prepare.EXTRA_SOURCES))


def test_prepare_stops_when_a_tier_is_missing_from_the_goldens(
        tmp_path, monkeypatch, mock_vllm):
    scratch = _three_smokes(tmp_path, monkeypatch, mock_vllm)
    d = scratch / f"ac2h-smoke-{prepare.SMOKE_TAGS[1]}"
    goldens = json.loads((d / "golden_prompts.json").read_text())
    kept = [g for g in goldens if g["trial"]["tier"] != "H3"]
    (d / "golden_prompts.json").write_text(json.dumps(kept))
    with pytest.raises(SystemExit):
        prepare.main(n_items=1800, scratch=scratch,
                     camp=tmp_path / "ac2h-campaign")
    assert any("golden coverage" in f for f in prepare.UNMET)
    assert not (tmp_path / "ac2h-campaign" / "GATE-PASSED").exists()


def test_prepare_stops_on_a_prompt_that_lost_its_shown_value(
        tmp_path, monkeypatch, mock_vllm):
    scratch = _three_smokes(tmp_path, monkeypatch, mock_vllm)
    d = scratch / f"ac2h-smoke-{prepare.SMOKE_TAGS[0]}"
    goldens = json.loads((d / "golden_prompts.json").read_text())
    hit = next(g for g in goldens if g["trial"]["shown"] is not None)
    hit["prompt"] = hit["prompt"].replace(str(hit["trial"]["shown"]), "XX")
    (d / "golden_prompts.json").write_text(json.dumps(goldens))
    with pytest.raises(SystemExit):
        prepare.main(n_items=1800, scratch=scratch,
                     camp=tmp_path / "ac2h-campaign")
    assert any("standalone" in f for f in prepare.UNMET)


def test_prepare_stops_on_a_high_parse_anomaly_rate(tmp_path, monkeypatch,
                                                 mock_vllm):
    scratch = _three_smokes(tmp_path, monkeypatch, mock_vllm)
    d = scratch / f"ac2h-smoke-{prepare.SMOKE_TAGS[2]}"
    raws = json.loads((d / "raw_samples.json").read_text())
    for r in raws[:len(raws) // 4]:
        r["status"] = "none"
    (d / "raw_samples.json").write_text(json.dumps(raws))
    with pytest.raises(SystemExit):
        prepare.main(n_items=1800, scratch=scratch,
                     camp=tmp_path / "ac2h-campaign")
    assert any("parse anomalies" in f for f in prepare.UNMET)


def test_prepare_stops_when_a_smoke_directory_is_absent(tmp_path, monkeypatch,
                                                     mock_vllm):
    scratch = _three_smokes(tmp_path, monkeypatch, mock_vllm)
    shutil.rmtree(scratch / f"ac2h-smoke-{prepare.SMOKE_TAGS[1]}")
    with pytest.raises(SystemExit):
        prepare.main(n_items=1800, scratch=scratch,
                     camp=tmp_path / "ac2h-campaign")
    assert any("table.txt exists" in f for f in prepare.UNMET)


def test_prepare_corpus_verification_catches_a_broken_stratification(tmp_path):
    prepare.UNMET.clear()
    corpus = b2h.gen_candidates(n=1800, seed=b2h.SEED)
    prepare.verify_corpus(corpus, 1800)
    assert not prepare.UNMET
    prepare.verify_corpus(corpus[:-100], 1800)
    assert any("corpus size" in f for f in prepare.UNMET)


def test_prepare_corpus_verification_requires_disjointness_from_the_base_corpus():
    """verify_corpus flags a single item whose operands match an item of the
    original arithmetic corpus."""
    from dataclasses import replace

    from evidence_integration import arithmetic_tasks as b2
    prepare.UNMET.clear()
    corpus = list(b2h.gen_candidates(n=1800, seed=b2h.SEED))
    frozen = b2.gen_candidates(n=600, seed=b2.SEED)
    intruder = next(f for f in frozen if f.template == corpus[0].template)
    corpus[0] = replace(corpus[0], ops=intruder.ops)
    prepare.verify_corpus(corpus, 1800)
    assert any("disjoint" in f for f in prepare.UNMET)


# ---------------------------------------- 8. mocked end-to-end: finish/sweep --
def _campaign_dirs(tmp_path, monkeypatch, n_arithmetic_frontier=None):
    out = tmp_path / "out"
    out.mkdir(parents=True)
    monkeypatch.setattr(run, "OUT", out)
    monkeypatch.setattr(run, "TAG", "tag")
    monkeypatch.setattr(run, "FAMILY", "qwen")
    monkeypatch.setattr(run, "EI_ARITHMETIC_CAMPAIGN", tmp_path / "ac2-campaign")
    monkeypatch.setattr(run, "CAL_CHUNKS", 1)
    monkeypatch.setattr(run, "SWEEP_CHUNKS", 2)
    if n_arithmetic_frontier is not None:
        d = tmp_path / "ac2-campaign" / "tag"
        d.mkdir(parents=True)
        (d / "frontier.json").write_text(
            json.dumps({"n_frontier": n_arithmetic_frontier}))
    return out


def _write_calibration(out, corpus, hit=lambda i: i % 2 == 0):
    """Write four calibration samples per item. crossfit puts even samples in
    the selection half and odd samples in the axis half, so an item correct
    only on sample 0 has c_select = 0.5 (inside the [0.1, 0.9] frontier
    window) and an item correct on every sample has c_select = 1.0. The
    `hit` items are therefore exactly the frontier."""
    rows = []
    for it in corpus:
        for s in range(4):
            outcome = int(s == 0) if hit(it.idx) else 1
            rows.append(dict(item=it.idx, sample=s, raw="x",
                             status="parsed", outcome=outcome))
    pl.DataFrame(rows).write_parquet(out / "calib-0.parquet")


def test_finish_records_both_frontiers_and_flags_the_violation(
        tmp_path, monkeypatch):
    out = _campaign_dirs(tmp_path, monkeypatch, n_arithmetic_frontier=40)
    monkeypatch.setattr(run, "FLOOR", 10_000)
    _write_calibration(out, CAMPAIGN_CORPUS)
    run.finish(CAMPAIGN_CORPUS)
    fr = json.loads((out / "frontier.json").read_text())
    assert fr["n_frontier_ac2"] == 40 and fr["ac2_source"] == "frontier.json"
    assert fr["n_frontier_ac2h"] == 90            # alternating items
    assert fr["n_frontier_combined"] == 130
    assert fr["floor_met"] is False and "below the floor" in fr["floor_note"]
    assert fr["sweep_items"] and set(fr["sweep_tiers"]) == set(b2h.TIERS)
    assert (out / "competence.parquet").exists()
    run.assert_sweep_provenance(fr["sweep_items"], CAMPAIGN_CORPUS)


def test_finish_marks_the_floor_met_when_the_combined_count_clears_it(
        tmp_path, monkeypatch):
    out = _campaign_dirs(tmp_path, monkeypatch, n_arithmetic_frontier=40)
    monkeypatch.setattr(run, "FLOOR", 50)
    _write_calibration(out, CAMPAIGN_CORPUS)
    run.finish(CAMPAIGN_CORPUS)
    fr = json.loads((out / "frontier.json").read_text())
    assert fr["floor_met"] is True and fr["floor_note"] is None


def test_finish_records_a_missing_base_frontier_as_not_evaluable(
        tmp_path, monkeypatch):
    out = _campaign_dirs(tmp_path, monkeypatch, n_arithmetic_frontier=None)
    _write_calibration(out, CAMPAIGN_CORPUS)
    run.finish(CAMPAIGN_CORPUS)
    fr = json.loads((out / "frontier.json").read_text())
    assert fr["ac2_source"] == "MISSING"
    assert fr["n_frontier_combined"] is None and fr["floor_met"] is False
    assert fr["sweep_items"]                      # sweep still proceeds


def test_sweep_writes_provenance_columns_and_is_idempotent(
        tmp_path, monkeypatch, mock_vllm):
    out = _campaign_dirs(tmp_path, monkeypatch, n_arithmetic_frontier=40)
    monkeypatch.setattr(run, "FLOOR", 50)
    _write_calibration(out, CAMPAIGN_CORPUS)
    run.finish(CAMPAIGN_CORPUS)
    llm = FakeLLM()
    run.sweep(llm, CAMPAIGN_CORPUS)
    df = pl.concat([pl.read_parquet(out / f"sweep-{c}.parquet")
                    for c in range(2)])
    assert set(df["corpus"].unique()) == {"AC2H"}
    assert set(df["tier"].unique()) <= set(b2h.TIERS)
    assert "partner_item" in df.columns
    assert df.height == len(json.loads(
        (out / "frontier.json").read_text())["sweep_items"]) * 55
    assert (out / "anomaly.json").exists()
    calls = list(llm.calls)
    run.sweep(llm, CAMPAIGN_CORPUS)                  # restart: chunks skipped
    assert llm.calls == calls


def test_sweep_set_stratifies_per_template_tier():
    """Selecting the sweep set tier by tier gives a sweep that spans the
    frontier's tiers, and a tier with no frontier items is reported as
    excluded rather than filled from other tiers."""
    from evidence_integration import arithmetic_extended_tasks as h
    from evidence_integration.arithmetic_competence import Competence
    corpus = h.gen_candidates(n=1800, seed=h.SEED)
    # frontier: H1 and H3 populated, H2 fully saturated (out of window)
    comps = []
    for it in corpus:
        c = 0.5 if it.tier in ("H1", "H3") else 0.99
        comps.append(Competence(it.idx, c, c, 24, 24))
    sweep_ids, excluded = [], {}
    by_tier = {t: [it for it in corpus if it.tier == t]
               for t in ("H1", "H2", "H3")}
    from evidence_integration.arithmetic_orchestration import select_sweep_items
    for tier, items_t in sorted(by_tier.items()):
        ids_t = {it.idx for it in items_t}
        comps_t = [c for c in comps if c.item in ids_t]
        s_ids, s_exc = select_sweep_items(comps_t, items_t, cap=840)
        sweep_ids += s_ids
        for k, v in s_exc.items():
            excluded[f"{k}:{tier}"] = v
    by_idx = {it.idx: it for it in corpus}
    tiers = {t: sum(1 for i in sweep_ids if by_idx[i].tier == t)
             for t in ("H1", "H2", "H3")}
    assert tiers["H1"] > 0 and tiers["H3"] > 0        # both frontier tiers
    assert tiers["H2"] == 0                            # saturated tier empty
    assert any(k.endswith(":H2") for k in excluded)    # and reported


def test_sweep_provenance_guard_accepts_the_d1_lineage():
    """Items of an additional pack, whose corpus tag starts with "AC2H" (here
    "AC2H-D1"), pass the sweep provenance check."""
    from dataclasses import replace
    d1ish = [replace(it, corpus="AC2H-D1") for it in SMOKE_CORPUS]
    run.assert_sweep_provenance([it.idx for it in d1ish], d1ish)
